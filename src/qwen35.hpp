#pragma once
#include "expert_cache.hpp"

namespace spillway {

class Qwen35 {
public:
    explicit Qwen35(const std::filesystem::path& path, unsigned slots);
    Vec step(unsigned id);
    void reset();
    const auto& routes() const { return routes_; }
    std::size_t misses() const { return cache_.misses(); }

private:
    struct Recurrent { Vec history, memory; };
    struct Attention { std::vector<_Float16> keys, values; };
    Vec linear(unsigned layer, const std::string& p, const Vec& x);
    Vec full(unsigned layer, const std::string& p, const Vec& x);
    Vec experts(unsigned layer, const std::string& p, const Vec& x);
    Vec project(const std::string& key, const Vec& input, unsigned rows) const;
    Vec weights(const std::string& key, std::size_t count) const;

    ModelFile model_;
    ExpertCache cache_;
    std::array<Recurrent, 40> recurrent_;
    std::array<Attention, 10> attention_;
    std::array<Choices, 40> routes_;
    unsigned position_ = 0;
    bool failed_ = false;
    static constexpr float eps = 1e-6f;
};

} // namespace spillway
