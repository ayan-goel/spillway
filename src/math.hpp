#pragma once
#include <cstddef>
#include <span>
#include <cstdint>
#include <vector>

namespace spillway {
using Vec = std::vector<float>;
using Bytes = std::span<const std::byte>;
struct Block {
    _Float16 scale;
    std::int8_t values[32];
};
static_assert(sizeof(Block) == 34);
std::vector<Block> pack_q8(std::span<const float> input);
float exp_approx(float x);
float silu(float value);
Vec decode_q8(Bytes blocks);
Vec matvec_q8(Bytes matrix, std::span<const float> input);
Vec matvec_q8_split(Bytes matrix, std::span<const float> input, unsigned workers);
void rms_norm(std::span<float> values, std::span<const float> weights, float epsilon);
} // namespace spillway
