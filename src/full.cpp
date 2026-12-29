#include "qwen35.hpp"
#include "attention.hpp"
#include <cmath>

namespace spillway {
namespace {
void rotate(std::span<float> head, unsigned position, const Vec& weights) {
    rms_norm(head, weights, 1e-6f);
    // For text the three IMRoPE axes have the same position. Only the
    // first 64 elements of each 256-wide head participate in rotation.
    float angle = float(position);
    const float ratio = std::pow(10000000.0f, -2.0f/64);
    for (unsigned i = 0; i < 32; ++i, angle *= ratio) {
        float c = std::cos(angle), s = std::sin(angle);
        float a = head[i], b = head[i+32];
        head[i] = a*c - b*s;
        head[i+32] = a*s + b*c;
    }
}
}

Vec Qwen35::full(unsigned layer, const std::string& p, const Vec& x) {
    auto& state = attention_[layer/4];
    auto q = project(p+"attn_q.weight", x, 8192);
    auto k = project(p+"attn_k.weight", x, 512);
    auto v = project(p+"attn_v.weight", x, 512);
    auto qnorm = weights(p+"attn_q_norm.weight", 256);
    auto knorm = weights(p+"attn_k_norm.weight", 256);
    for (unsigned i = 0; i < 2; ++i)
        rotate(std::span(k).subspan(i*256, 256), position_, knorm);
    state.keys.insert(state.keys.end(), k.begin(), k.end());
    state.values.insert(state.values.end(), v.begin(), v.end());

    Vec output(4096);
    for (unsigned h = 0; h < 16; ++h) {
        // The checkpoint interleaves a query and its output gate per head.
        auto query = std::span(q).subspan(h*512, 256);
        auto gate = std::span(q).subspan(h*512+256, 256);
        auto out = std::span(output).subspan(h*256, 256);
        rotate(query, position_, qnorm);
        float peak = -INFINITY, sum = 0;
        for (unsigned t = 0; t <= position_; ++t) {
            const auto offset = t*512 + (h/8)*256;
            auto* value = state.values.data() + offset;
            float score = attention_dot<256>(query.data(), state.keys.data()+offset) / 16;
            float weight = 1, factor = 1;
            if (score > peak) {
                factor = std::exp(peak-score);
                for (auto& a : out) a *= factor;
                peak = score;
            } else {
                weight = std::exp(score-peak);
            }
            sum = std::fma(sum, factor, weight);
            for (unsigned j = 0; j < 256; ++j) out[j] = std::fma(weight, float(value[j]), out[j]);
        }
        float inv = 1.0f / sum;
        for (unsigned j = 0; j < 256; ++j)
            out[j] = (out[j] * inv) * (1.0f/(1.0f+std::exp(-gate[j])));
    }
    return project(p+"attn_output.weight", output, 2048);
}

} // namespace spillway
