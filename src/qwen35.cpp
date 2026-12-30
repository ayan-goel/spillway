#include "qwen35.hpp"
#include "kmath.hpp"
#include "parallel.hpp"
#include <cstring>

namespace spillway {

Qwen35::Qwen35(const std::filesystem::path& path, unsigned slots, bool prefetch, Head head,
               Retention policy, Schedule schedule, Backing backing)
    : model_(path), cache_(path, slots, prefetch, policy, backing), output_(std::move(head)),
      prefetch_(prefetch), schedule_(schedule) {
    // These dimensions define both recurrent state and expert slot layout.
    // Reject unsupported variants before any layer can consume a tensor.
    for (auto [name, value] : std::initializer_list<std::pair<std::string, unsigned>>{
        {"embedding_length", 2048}, {"attention.head_count", 16}, {"attention.head_count_kv", 2},
        {"attention.key_length", 256}, {"attention.value_length", 256}, {"rope.dimension_count", 64},
        {"expert_count", 256}, {"expert_used_count", 8}, {"expert_feed_forward_length", 512},
        {"expert_shared_feed_forward_length", 512}, {"ssm.state_size", 128}, {"ssm.group_count", 16},
        {"ssm.time_step_rank", 32}, {"ssm.conv_kernel", 4}, {"ssm.inner_size", 4096},
        {"full_attention_interval", 4}}) {
        if (model_.integer("qwen35moe." + name) != value)
            throw std::invalid_argument("Unsupported model parameter: " + name);
    }
    if (model_.integer("qwen35moe.context_length") < capacity ||
        model_.number("qwen35moe.attention.layer_norm_rms_epsilon") != eps ||
        model_.number("qwen35moe.rope.freq_base") != 10000000.0f)
        throw std::invalid_argument("Unsupported attention configuration");
    for (auto name : {"token_embd.weight", "output.weight"}) {
        const auto& t = model_.tensor(name);
        if (t.type != (t.name == "output.weight" ? 14u : 8u) ||
            t.shape != std::vector<std::uint64_t>{2048, 248320})
            throw std::invalid_argument("Unexpected vocabulary layout");
    }
}

Vec Qwen35::weights(const std::string& key, std::size_t count) const {
    const auto& t = model_.tensor(key);
    if (t.type != 0 || t.size != count * sizeof(float))
        throw std::invalid_argument("Unexpected float tensor " + key);
    Vec out(count);
    std::memcpy(out.data(), model_.data(key).data(), t.size);
    return out;
}

Vec Qwen35::project(const std::string& key, const Vec& input, unsigned rows) const {
    const auto& t = model_.tensor(key);
    if (t.type != 8 || t.shape != std::vector<std::uint64_t>{input.size(), rows})
        throw std::invalid_argument("Unexpected Q8 tensor " + key);
    // Large attention projections amortize dispatch. Keep narrow control
    // matrices and the small shared expert serial to avoid extra barriers.
    constexpr unsigned workers = 6;
    return matvec_q8_split(model_.data(key), input, t.size >= 4*1024*1024 ? workers : 1);
}

void Qwen35::reset() {
    // Clear sequence history after warmup without evicting immutable weights.
    // A poisoned decoder still requires reconstruction after a read failure.
    for (auto& layer : recurrent_) {
        std::fill(layer.memory.begin(), layer.memory.end(), 0);
        std::fill(layer.history.begin(), layer.history.end(), 0);
    }
    for (auto& layer : attention_) {
        layer.keys.clear();
        layer.values.clear();
    }
    position_ = 0;
}

Vec Qwen35::forward(unsigned id, bool forecast, StepProfile* profile, bool need_logits) {
    StageClock clock(profile);
    if (position_ >= capacity || id >= 248320 || failed_)
        throw std::invalid_argument("Invalid token, context or decoder state");
    // In-place recurrent updates cannot be replayed after a failed layer.
    // A failed step requires a new decoder instead of a partially advanced state.
    failed_ = true;
    constexpr std::size_t stride = 2048/32*34;
    auto x = decode_q8(model_.data("token_embd.weight").subspan(id*stride, stride));
    for (unsigned l = 0; l < 40; ++l) {
        auto p = "blk." + std::to_string(l) + ".";
        auto norm = x;
        clock.mark(Stage::residual);
        if (forecast || prefetch_) {
            // Omit the unknown attention update for speculative I/O only.
            // The true post-attention ranking always selects the weights.
            std::array<float, 256> scores{};
            rms_norm(norm, weights(p+"post_attention_norm.weight", 2048), eps);
            forecasts_[l] = rank(p, norm, scores);
            if (prefetch_) cache_.predict(l, forecasts_[l]);
            norm = x;
            clock.mark(Stage::forecast);
        }
        rms_norm(norm, weights(p+"attn_norm.weight", 2048), eps);
        auto update = l%4 == 3 ? full(l, p, norm) : linear(l, p, norm);
        clock.mark(Stage::attention);
        for (unsigned j = 0; j < x.size(); ++j) x[j] += update[j];
        norm = x;
        rms_norm(norm, weights(p+"post_attention_norm.weight", 2048), eps);
        clock.mark(Stage::residual);
        auto ffn = experts(l, p, norm, clock);
        for (unsigned j = 0; j < x.size(); ++j) x[j] += ffn[j];
    }
    clock.mark(Stage::residual);
    Vec result;
    // Output normalization and the head do not feed attention or recurrent
    // state. Omit both for known prompt IDs to avoid a 417 MB scan per ID.
    if (need_logits) {
        rms_norm(x, weights("output_norm.weight", 2048), eps);
        if (output_) {
            result = output_(x);
            if (result.size() != 248320) throw std::runtime_error("Vocabulary size mismatch");
        } else {
            const auto head = model_.data("output.weight");
            // Output rows are independent. Split the 417 MB head without changing
            // the reduction order of a single logit or copying the vocabulary matrix.
            result.resize(248320);
            parallel_eight(8, [&](unsigned i) {
                auto logits = matvec_k(14, head.subspan(i*(head.size()/8), head.size()/8), x);
                std::copy(logits.begin(), logits.end(), result.begin()+i*logits.size());
            });
        }
        clock.mark(Stage::output);
    }
    ++position_;
    failed_ = false;
    return result;
}

} // namespace spillway
