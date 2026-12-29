#pragma once
#include "math.hpp"
#include <memory>
#include <functional>

namespace spillway {

enum class MetalFormat { q8_0, q6_k };

// The caller owns the immutable page-aligned backing region for this object's
// lifetime. Input and result staging are reused by one serial decoder.
class MetalMatrix {
public:
    explicit MetalMatrix(Bytes weights, MetalFormat format = MetalFormat::q8_0);
    ~MetalMatrix();
    Vec multiply(Bytes matrix, std::span<const float> input);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The returned function borrows the output tensor's page-backed mapping.
std::function<Vec(std::span<const float>)> make_metal_head(Bytes matrix);

} // namespace spillway
