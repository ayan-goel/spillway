#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace spillway {
using Vec = std::vector<float>;
using Bytes = std::span<const std::byte>;
float silu(float value);
Vec decode_q8(Bytes blocks);
Vec matvec_q8(Bytes matrix, std::span<const float> input);
void rms_norm(std::span<float> values, std::span<const float> weights, float epsilon);
} // namespace spillway
