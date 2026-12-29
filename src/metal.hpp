#pragma once
#include "math.hpp"
#include <memory>

namespace spillway {

// The caller owns the immutable page-aligned backing region for this object's
// lifetime. Input and result staging are reused by one serial decoder.
class MetalQ8 {
public:
    explicit MetalQ8(Bytes weights);
    ~MetalQ8();
    Vec multiply(Bytes matrix, std::span<const float> input);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace spillway
