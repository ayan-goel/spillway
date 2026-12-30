#include "kmath.hpp"
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spillway {
namespace {

KInput pack(const float* x) {
    float extreme = 0;
    for (int i = 0; i < 256; ++i) {
        if (!std::isfinite(x[i])) throw std::invalid_argument("Nonfinite activation");
        if (std::abs(x[i]) > std::abs(extreme)) extreme = x[i];
    }
    KInput a;
    if (extreme == 0) return a;
    // Q8_K uses the signed extremum so the largest magnitude maps to -127.
    const float inv = -127.0f / extreme;
    if (!std::isfinite(inv)) throw std::invalid_argument("KInput scale overflow");
    a.scale = 1.0f / inv;
    for (int i = 0; i < 256; ++i) {
        a.values[i] = static_cast<std::int8_t>(std::nearbyint(x[i] * inv));
        a.sums[i/32] += a.values[i];
    }
    return a;
}

float half(const std::uint8_t* p) {
    _Float16 raw;
    std::memcpy(&raw, p, sizeof(raw));
    return raw;
}

template<bool five>
float affine(const std::uint8_t* w, const KInput& a, float sum) {
    const auto* meta = w + 4;
    const auto* low = w + (five ? 48 : 16);
    int bias = 0;
    int32x4_t sums[2]{};

    for (int g = 0; g < 8; ++g) {
        // Each Q4_K/Q5_K superblock packs eight six-bit scales and minima
        // into twelve bytes. The second quartet borrows the first one's high bits.
        const int scale = g < 4 ? meta[g]&63 : (meta[g+4]&15) | ((meta[g-4]>>6)<<4);
        const int minimum = g < 4 ? meta[g+4]&63 : (meta[g+4]>>4) | ((meta[g]>>6)<<4);
        auto partial = vdupq_n_s32(0);
        for (int j = 0; j < 32; j += 16) {
            auto q = vld1q_u8(low + (g/2)*32 + j);
            q = g%2 ? vshrq_n_u8(q, 4) : vandq_u8(q, vdupq_n_u8(15));
            if constexpr (five) {
                auto high = vshlq_u8(vld1q_u8(w + 16 + j), vdupq_n_s8(4-g));
                q = vorrq_u8(q, vandq_u8(high, vdupq_n_u8(16)));
            }
            partial = vdotq_s32(partial, vreinterpretq_s8_u8(q), vld1q_s8(a.values + g*32 + j));
        }
        // Independent lanes postpone the horizontal sum until all eight
        // groups are scaled. Even Q5_K is bounded by 31*128*63*256,
        // so integer regrouping preserves the exact dot product.
        sums[g%2] = vmlaq_n_s32(sums[g%2], partial, scale);
        bias += minimum * a.sums[g];
    }
    const int dot = vaddvq_s32(vaddq_s32(sums[0], sums[1]));
    float d = half(w) * a.scale, m = half(w+2) * a.scale;
    // The two formats have different accumulation order in the ARM reference.
    if constexpr (five) return sum + (d * dot - m * bias);
    sum -= m * bias;
    return sum + d * dot;
}

float symmetric(const std::uint8_t* w, const KInput& a, float sum) {
    int dot = 0;
    for (int g = 0; g < 16; ++g) {
        // The Q6_K vocabulary head stores low nibbles in two 128-value slabs.
        // Each 16-value group has its own signed multiplier.
        const int offset = (g/8)*64 + (g%4)*16;
        auto lo = vld1q_u8(w + offset);
        lo = g&4 ? vshrq_n_u8(lo, 4) : vandq_u8(lo, vdupq_n_u8(15));
        auto hi = vld1q_u8(w + 128 + (g/8)*32 + (g%2)*16);
        hi = vshlq_u8(hi, vdupq_n_s8(4-2*((g/2)%4)));
        auto q = vorrq_u8(lo, vandq_u8(hi, vdupq_n_u8(48)));
        auto values = vsubq_s8(vreinterpretq_s8_u8(q), vdupq_n_s8(32));
        auto partial = vdotq_s32(vdupq_n_s32(0), values, vld1q_s8(a.values+g*16));
        dot += static_cast<std::int8_t>(w[192+g]) * vaddvq_s32(partial);
    }
    return sum + (half(w+208) * a.scale) * dot;
}

template<unsigned type, unsigned block_bytes>
Vec evaluate(Bytes matrix, std::span<const float> x) {
    auto input = pack_k(x);
    const auto stride = block_bytes * input.size();
    if (matrix.empty() || matrix.size() % stride) throw std::invalid_argument("Truncated K matrix");
    Vec result(matrix.size()/stride);
    auto* weights = reinterpret_cast<const std::uint8_t*>(matrix.data());
    for (auto& value : result) {
        for (const auto& a : input) {
            if constexpr (type == 14) value = symmetric(weights, a, value);
            else value = affine<type == 13>(weights, a, value);
            weights += block_bytes;
        }
    }
    return result;
}

} // namespace

std::vector<KInput> pack_k(std::span<const float> x) {
    if (x.empty() || x.size()%256) throw std::invalid_argument("Expected whole K blocks");
    std::vector<KInput> input(x.size()/256);
    for (std::size_t k = 0; k < input.size(); ++k) input[k] = pack(x.data() + k*256);
    return input;
}

Vec matvec_k(unsigned type, Bytes matrix, std::span<const float> x) {
    switch (type) {
        case 12: return evaluate<12, 144>(matrix, x);
        case 13: return evaluate<13, 176>(matrix, x);
        case 14: return evaluate<14, 210>(matrix, x);
        default: throw std::invalid_argument("Unsupported K type");
    }
}

} // namespace spillway
