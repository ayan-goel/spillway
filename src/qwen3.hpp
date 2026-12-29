#pragma once
#include "gguf.hpp"
#include "math.hpp"
#include <functional>

namespace spillway {

class Qwen3 {
public:
    static constexpr std::size_t capacity = 128;
    using Projection = std::function<Vec(Bytes, std::span<const float>)>;
    explicit Qwen3(const ModelFile& model, Projection project = matvec_q8);
    Vec step(std::uint32_t token);
    // Attention visits only positions written since reset, so old storage can be reused.
    void reset() { position_ = 0; }

private:
    struct Cache { std::vector<_Float16> keys, values; };
    Vec weights(const std::string& name, std::size_t width) const;
    Vec project(const std::string& name, const Vec& input, std::size_t rows) const;
    Vec attention(std::size_t layer, const std::string& prefix, const Vec& x);
    void rotate(Vec& v, const Vec& norm) const;

    const ModelFile& model_;
    Projection projection_;
    std::vector<Cache> cache_;
    std::size_t position_ = 0;
    float epsilon_, base_;
};

} // namespace spillway
