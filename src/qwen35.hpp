#pragma once
#include "expert_cache.hpp"
#include "profile.hpp"
#include <functional>

namespace spillway {

class Qwen35 {
public:
    // Ten full-attention layers use 20 KiB of KV per position. This limit
    // bounds their combined payload to 40 MiB without changing recurrent state.
    static constexpr unsigned capacity = 2048;
    enum class Schedule { barrier, overlap };
    using Head = std::function<Vec(std::span<const float>)>;
    explicit Qwen35(const std::filesystem::path& path, unsigned slots, bool prefetch = false,
                    Head head = {}, Retention policy = Retention::lru,
                    Schedule schedule = Schedule::barrier, Backing backing = Backing::direct);
    Vec step(unsigned id, bool forecast = false, StepProfile* profile = nullptr) {
        return forward(id, forecast, profile, true);
    }
    void ingest(unsigned id) { forward(id, false, nullptr, false); }
    const auto& forecasts() const { return forecasts_; }
    void reset();
    const auto& routes() const { return routes_; }
    std::size_t issued() const { return cache_.issued(); }
    std::size_t useful() const { return cache_.useful(); }
    std::size_t misses() const { return cache_.misses(); }

private:
    Vec forward(unsigned id, bool forecast, StepProfile* profile, bool need_logits);
    struct Recurrent { Vec history, memory; };
    struct Attention { std::vector<_Float16> keys, values; };
    Vec linear(unsigned layer, const std::string& p, const Vec& x);
    Vec full(unsigned layer, const std::string& p, const Vec& x);
    Choices rank(const std::string& prefix, const Vec& input, std::array<float, 256>& scores) const;
    Vec experts(unsigned layer, const std::string& p, const Vec& x, StageClock& clock);
    Vec project(const std::string& key, const Vec& input, unsigned rows) const;
    Vec weights(const std::string& key, std::size_t count) const;

    ModelFile model_;
    ExpertCache cache_;
    std::array<Recurrent, 40> recurrent_;
    std::array<Attention, 10> attention_;
    std::array<Choices, 40> routes_{}, forecasts_{};
    unsigned position_ = 0;
    Head output_;
    bool prefetch_;
    Schedule schedule_;
    bool failed_ = false;
    static constexpr float eps = 1e-6f;
};

} // namespace spillway
