#include "math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace spillway {
namespace {

struct Block {
    _Float16 scale;
    std::int8_t values[32];
};
static_assert(sizeof(Block) == 34);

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

Vec matvec_q8(Bytes matrix, std::span<const float> input) {
    if (input.empty() || input.size() % 32) throw std::invalid_argument("Invalid input width");
    const auto blocks = input.size() / 32;
    const auto stride = blocks * sizeof(Block);
    if (matrix.empty() || matrix.size() % stride) throw std::invalid_argument("Incomplete Q8_0 row");

    // Quantize once per input. Every output row reuses these blocks, so the
    // inner loop needs no full-size floating-point copy of the weight matrix.
    std::vector<Block> x(blocks);
    for (std::size_t k = 0; k < blocks; ++k) x[k] = quantize(input.data() + k * 32);
    Vec out(matrix.size() / stride);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto* row = matrix.data() + i * stride;
        float sum = 0;
        for (std::size_t k = 0; k < blocks; ++k) {
            const auto b = load(row + k * sizeof(Block));
            int dot = 0;
            for (int j = 0; j < 32; ++j) dot += b.values[j] * x[k].values[j];
            sum += dot * (static_cast<float>(b.scale) * static_cast<float>(x[k].scale));
        }
        out[i] = sum;
    }
    return out;
}

void rms_norm(std::span<float> values, std::span<const float> weights, float epsilon) {
    if (values.empty() || values.size() != weights.size())
        throw std::invalid_argument("RMSNorm shape mismatch");
    double sum = 0;
    for (float v : values) sum += static_cast<double>(v) * v;
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / values.size()) + epsilon);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] *= scale * weights[i];
}

} // namespace spillway
