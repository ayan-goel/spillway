#pragma once
#include "math.hpp"
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spillway {

// Qwen3.5's 128-wide recurrent heads and 2048-wide routers are both
// multiples of sixteen. Preserve the reference CPU's pairwise reduction.
template<class Load>
inline float dot_reduce(const float* x, std::size_t count, Load load) {
    if (count % 16) throw std::invalid_argument("Misaligned dot length");
    float32x4_t sums[4]{};
    for (std::size_t i = 0; i < count; i += 16) {
        for (unsigned j = 0; j < 4; ++j)
            sums[j] = vfmaq_f32(sums[j], vld1q_f32(x+i+j*4), load(i+j*4));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[2]), vaddq_f32(sums[1], sums[3])));
}

inline float dot_f32(const float* x, const float* y, std::size_t count) {
    return dot_reduce(x, count, [y](std::size_t i) { return vld1q_f32(y+i); });
}

inline float dot_mapped(std::span<const float> x, Bytes row) {
    if (row.size() != x.size_bytes()) throw std::invalid_argument("Truncated router row");
    return dot_reduce(x.data(), x.size(), [row](std::size_t i) {
        // A file mapping provides bytes with no float alignment guarantee.
        // Fixed-size copies let Clang use vector loads without aliasing casts.
        float32x4_t v;
        std::memcpy(&v, row.data()+i*sizeof(float), sizeof(v));
        return v;
    });
}

inline void delta_update(std::span<float> state, std::span<const float> query,
                         std::span<const float> key, std::span<const float> value,
                         float decay, float beta, std::span<float> output) {
    constexpr std::size_t n = 128;
    if (state.size() != n*n || query.size() != n || key.size() != n ||
        value.size() != n || output.size() != n)
        throw std::invalid_argument("Invalid delta head shape");
    // Store one contiguous row per value channel. Decay the old state before
    // predicting the value, then apply only the innovation along the key.
    for (std::size_t j = 0; j < n; ++j) {
        auto* row = state.data() + j*n;
        for (unsigned i = 0; i < n; ++i) row[i] *= decay;
        const float delta = beta * (value[j] - dot_f32(row, key.data(), n));
        for (unsigned i = 0; i < n; ++i) row[i] = std::fma(key[i], delta, row[i]);
        output[j] = dot_f32(row, query.data(), n) * (1.0f/std::sqrt(float(n)));
    }
}

} // namespace spillway
