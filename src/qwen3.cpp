#include "qwen3.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#endif
#include <stdexcept>

namespace spillway {
namespace {
constexpr std::size_t width = 2048, hidden = 6144, vocab = 151936;
constexpr std::size_t head = 128, queries = 16, groups = 8, kv = groups * head;
constexpr std::size_t layers = 28;

float attention_dot(const float* q, const _Float16* k) {
    // b13791 widens cached keys and keeps the query in FP32. Accumulate
    // in 64-element chunks to match its two partial dot products per head.
    float total = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (std::size_t start = 0; start < head; start += 64) {
        float32x4_t sums[4]{};
        for (std::size_t i = start; i < start + 64; i += 4) {
            float16x4_t key;
            std::memcpy(&key, k+i, sizeof(key));
            auto& lane = sums[(i / 4) % 4];
            lane = vfmaq_f32(lane, vld1q_f32(q+i), vcvt_f32_f16(key));
        }
        total += vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[2]), vaddq_f32(sums[1], sums[3])));
    }
#else
    for (std::size_t i = 0; i < head; ++i) total += q[i] * float(k[i]);
#endif
    return total;
}
}

Qwen3::Qwen3(const ModelFile& model, Projection project)
    : model_(model), projection_(std::move(project)), cache_(layers) {
    // Only the pinned dense layout uses these projection strides and tied logits.
    // Fail before inference rather than treating an MoE checkpoint as dense.
    if (model.architecture() != "qwen3" || model.integer("qwen3.block_count") != layers ||
        model.integer("qwen3.embedding_length") != width ||
        model.integer("qwen3.feed_forward_length") != hidden ||
        model.integer("qwen3.attention.head_count") != queries ||
        model.integer("qwen3.attention.head_count_kv") != groups ||
        model.integer("qwen3.attention.key_length") != head ||
        model.integer("qwen3.attention.value_length") != head ||
        model.integer("qwen3.context_length") < capacity)
        throw std::invalid_argument("Expected Qwen3-1.7B");
    epsilon_ = model.number("qwen3.attention.layer_norm_rms_epsilon");
    base_ = model.number("qwen3.rope.freq_base");
    if (!(epsilon_ > 0 && base_ > 0 && std::isfinite(epsilon_) && std::isfinite(base_)))
        throw std::invalid_argument("Invalid normalization or rotation parameters");
    for (auto& t : model.tensors())
        if (t.name == "output.weight") throw std::invalid_argument("Expected tied embeddings");
    const auto& t = model.tensor("token_embd.weight");
    if (t.type != 8 || t.shape != std::vector<std::uint64_t>{width, vocab})
        throw std::invalid_argument("Invalid embedding table");
}

Vec Qwen3::weights(const std::string& name, std::size_t n) const {
    const auto& t = model_.tensor(name);
    if (t.type != 0 || t.shape != std::vector<std::uint64_t>{n})
        throw std::invalid_argument("Invalid normalization vector " + name);
    Vec out(n);
    std::memcpy(out.data(), model_.data(name).data(), t.size);
    return out;
}

Vec Qwen3::project(const std::string& name, const Vec& x, std::size_t rows) const {
    const auto& t = model_.tensor(name);
    if (t.type != 8 || t.shape != std::vector<std::uint64_t>{x.size(), rows})
        throw std::invalid_argument("Invalid Q8_0 matrix " + name);
    return projection_(model_.data(name), x);
}

void Qwen3::rotate(Vec& v, const Vec& norm) const {
    for (std::size_t offset = 0; offset < v.size(); offset += head) {
        auto h = std::span(v).subspan(offset, head);
        rms_norm(h, norm, epsilon_);
        // Qwen pairs the first half of a head with the second half for RoPE.
        float theta = static_cast<float>(position_);
        const float ratio = std::pow(base_, -2.0f / head);
        for (std::size_t j = 0; j < head/2; ++j, theta *= ratio) {
            const float c = std::cos(theta), s = std::sin(theta);
            const float a = h[j], b = h[j + head/2];
            h[j] = a*c - b*s;
            h[j + head/2] = a*s + b*c;
        }
    }
}

Vec Qwen3::attention(std::size_t layer, const std::string& p, const Vec& x) {
    auto q = project(p+"attn_q.weight", x, width);
    auto k = project(p+"attn_k.weight", x, kv);
    auto v = project(p+"attn_v.weight", x, kv);
    rotate(q, weights(p+"attn_q_norm.weight", head));
    rotate(k, weights(p+"attn_k_norm.weight", head));

    // Each query pair shares one KV head. Store rotated keys once per position.
    auto& [keys, values] = cache_[layer];
    keys.resize((position_ + 1)*kv);
    values.resize(keys.size());
    std::copy(k.begin(), k.end(), keys.begin() + position_*kv);
    std::copy(v.begin(), v.end(), values.begin() + position_*kv);
    Vec output(width);
    for (std::size_t h = 0; h < queries; ++h) {
        const auto offset = (h / (queries/groups)) * head;
        auto* out = output.data() + h*head;
        float peak = -INFINITY, sum = 0;
        for (std::size_t t = 0; t <= position_; ++t) {
            const auto* key = keys.data() + t*kv + offset;
            const auto* value = values.data() + t*kv + offset;
            const float score = attention_dot(q.data() + h*head, key) * (1.0f/std::sqrt(float(head)));
            // Online softmax rescales prior contributions when the maximum
            // changes, avoiding a score buffer for each query head.
            float weight = 1.0f, factor = 1.0f;
            if (score > peak) {
                factor = std::exp(peak - score);
                for (std::size_t j = 0; j < head; ++j) out[j] *= factor;
                peak = score;
            } else {
                weight = std::exp(score - peak);
            }
            sum = std::fma(sum, factor, weight);
            for (std::size_t j = 0; j < head; ++j) out[j] = std::fma(weight, float(value[j]), out[j]);
        }
        const float inv = 1.0f / sum;
        for (std::size_t j = 0; j < head; ++j) out[j] *= inv;
    }
    return project(p+"attn_output.weight", output, width);
}

Vec Qwen3::step(std::uint32_t token) {
    // Bound the FP16 KV cache to 14 MiB for this correctness reference.
    if (token >= vocab || position_ >= capacity) throw std::out_of_range("Token or context limit");
    constexpr auto stride = width / 32 * 34;
    auto x = decode_q8(model_.data("token_embd.weight").subspan(token*stride, stride));
    for (std::size_t layer = 0; layer < layers; ++layer) {
        const auto p = "blk." + std::to_string(layer) + ".";
        Vec norm = x;
        rms_norm(norm, weights(p+"attn_norm.weight", width), epsilon_);
        auto attn = attention(layer, p, norm);
        for (std::size_t i = 0; i < width; ++i) x[i] += attn[i];

        norm = x;
        rms_norm(norm, weights(p+"ffn_norm.weight", width), epsilon_);
        auto gate = project(p+"ffn_gate.weight", norm, hidden);
        auto up = project(p+"ffn_up.weight", norm, hidden);
        for (std::size_t i = 0; i < hidden; ++i)
            gate[i] = up[i] * silu(gate[i]);
        auto delta = project(p+"ffn_down.weight", gate, width);
        for (std::size_t i = 0; i < width; ++i) x[i] += delta[i];
    }
    rms_norm(x, weights("output_norm.weight", width), epsilon_);
    auto logits = project("token_embd.weight", x, vocab);
    ++position_;
    return logits;
}

} // namespace spillway
