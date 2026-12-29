#pragma once
#include "gguf.hpp"
#include "math.hpp"

namespace spillway {

class Qwen3 {
public:
    static constexpr std::size_t capacity = 128;
    explicit Qwen3(const ModelFile& model);
    Vec step(std::uint32_t token);

private:
    struct Cache { std::vector<_Float16> keys, values; };
    Vec weights(const std::string& name, std::size_t width) const;
    Vec project(const std::string& name, const Vec& input, std::size_t rows) const;
    Vec attention(std::size_t layer, const std::string& prefix, const Vec& x);
    void rotate(Vec& v, const Vec& norm) const;

    const ModelFile& model_;
    std::vector<Cache> cache_;
    std::size_t position_ = 0;
    float epsilon_, base_;
};

} // namespace spillway
