#pragma once
#include "math.hpp"

namespace spillway {
Vec matvec_k(unsigned type, Bytes matrix, std::span<const float> x);
}
