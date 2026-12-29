#include "qwen35.hpp"
#include "delta.hpp"
#include "parallel.hpp"

namespace spillway {

Vec Qwen35::linear(unsigned layer, const std::string& p, const Vec& x) {
    auto& state = recurrent_[layer];
    if (position_ == 0) {
        state.history.resize(3 * 8192);
        state.memory.resize(32 * 128 * 128);
    }
    auto mixed = project(p+"attn_qkv.weight", x, 8192);
    const auto z = project(p+"attn_gate.weight", x, 4096);
    auto kernel = weights(p+"ssm_conv1d.weight", 4*8192);
    // The causal convolution uses three prior raw projections. Never feed the
    // convolved result back into its own history.
    for (unsigned i = 0; i < mixed.size(); ++i) {
        auto* h = state.history.data() + 3*i;
        const float* w = kernel.data() + 4*i;
        float value = 0;
        for (unsigned t = 0; t < 3; ++t) value += h[t] * w[t];
        value += mixed[i] * w[3];
        h[0] = h[1];
        h[1] = h[2];
        h[2] = mixed[i];
        mixed[i] = silu(value);
    }
    constexpr float inv = 1.0f / 11.313708498984761f;
    // Q and K use RMS(epsilon / head_width) followed by inverse root width.
    // Preserve both rounding steps before the 32 value heads reuse them.
    const Vec ones(128, 1);
    for (unsigned i = 0; i < 4096; i += 128) {
        auto part = std::span(mixed).subspan(i, 128);
        rms_norm(part, ones, eps / 128);
        for (auto& value : part) value *= inv;
    }
    auto alpha = project(p+"ssm_alpha.weight", x, 32);
    auto beta = project(p+"ssm_beta.weight", x, 32);
    auto decay = weights(p+"ssm_a", 32);
    auto bias = weights(p+"ssm_dt.bias", 32);
    auto norm = weights(p+"ssm_norm.weight", 128);
    Vec result(4096);
    parallel_eight(8, [&](unsigned group) {
        for (unsigned i = group*4; i < group*4+4; ++i) {
            const float a = alpha[i] + bias[i];
            const float softplus = a > 20 ? a : std::log1p(std::exp(a));
            const float factor = std::exp(decay[i] * softplus);
            const float update = 1.0f / (1.0f + std::exp(-beta[i]));
            const auto data = std::span<const float>(mixed);
            auto output = std::span(result).subspan(i*128, 128);
            // GDN repeats Q/K heads cyclically, unlike grouped full attention.
            const auto offset = (i%16)*128;
            delta_update(std::span(state.memory).subspan(i*16384, 16384),
                         data.subspan(offset, 128), data.subspan(2048+offset, 128),
                         data.subspan(4096+i*128, 128), factor, update, output);
            rms_norm(output, norm, eps);
            for (unsigned j = 0; j < 128; ++j) output[j] *= silu(z[i*128+j]);
        }
    });
    return project(p+"ssm_out.weight", result, 2048);
}

} // namespace spillway
