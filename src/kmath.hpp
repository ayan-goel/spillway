#pragma once
#include "math.hpp"

namespace spillway {
struct KInput {
    float scale{};
    std::int8_t values[256]{};
    int sums[8]{};
};
static_assert(sizeof(KInput) == 292);
std::vector<KInput> pack_k(std::span<const float> x);
Vec matvec_k(unsigned type, Bytes matrix, std::span<const float> x);
}
