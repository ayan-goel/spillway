#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace spillway {

// Match the eight-thread CPU reference's reduction boundaries. It rounds
// KV capacity to 256 rows and partitions at 512 padded rows. The grouping
// changes FP32 rounding even when every masked row contributes zero.
constexpr unsigned attention_chunk(unsigned count) {
    return count <= 256 ? count : ((count + 255) / 256) * 32;
}

template<std::size_t Width>
struct AttentionSum {
    float peak = -INFINITY;
    float mass = 0;
    std::array<float, Width> values{};

    template<class Row>
    void add(float score, const Row& value) {
        float weight = 1, factor = 1;
        if (score > peak) {
            factor = std::exp(peak-score);
            for (auto& v : values) v *= factor;
            peak = score;
        } else {
            weight = std::exp(score-peak);
        }
        mass = std::fma(mass, factor, weight);
        for (std::size_t j = 0; j < Width; ++j)
            values[j] = std::fma(weight, float(value[j]), values[j]);
    }

    void merge(const AttentionSum& next) {
        // Rescale both unnormalized sums to their common maximum. Averaging
        // already normalized chunks would overweight a short final chunk.
        float high = std::max(peak, next.peak);
        float left = std::exp(peak-high), right = std::exp(next.peak-high);
        for (std::size_t j = 0; j < Width; ++j)
            values[j] = values[j]*left + next.values[j]*right;
        mass = mass*left + next.mass*right;
        peak = high;
    }
};

template<std::size_t Width, class Score, class Value>
std::array<float, Width> reduce_attention(unsigned count, Score score, Value value) {
    // An empty key range has zero softmax mass and cannot be normalized.
    if (!count) throw std::invalid_argument("Empty attention context");
    const unsigned chunk = attention_chunk(count);
    AttentionSum<Width> total;
    for (unsigned begin = 0; begin < count; begin += chunk) {
        AttentionSum<Width> part;
        for (unsigned t = begin; t < std::min(begin+chunk, count); ++t)
            part.add(score(t), value(t));
        if (!begin) total = part;
        else total.merge(part);
    }
    const float inv = 1.0f / total.mass;
    for (auto& v : total.values) v *= inv;
    return total.values;
}

} // namespace spillway
