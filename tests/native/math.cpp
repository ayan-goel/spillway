#include "math.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
using namespace spillway;

void near(float x, float y) {
    if (!(std::abs(x-y) < 1e-5f)) throw std::runtime_error("Unexpected math result");
}

int main() {
    // FP16 scales 0.5 and 2.0 with signed values at opposite block boundaries.
    std::array<std::byte, 68> blocks{};
    blocks[1] = std::byte{0x38};
    blocks[2] = std::byte{0xfe};
    blocks[35] = std::byte{0x40};
    blocks[67] = std::byte{3};
    Vec row = decode_q8(blocks);
    near(row.at(0), -1);
    near(row.at(63), 6);
    Vec x(32, 0);
    x[0] = 127;
    x[31] = -3;
    auto y = matvec_q8(blocks, x);
    near(y.at(0), -127);
    near(y.at(1), -18);
    near(matvec_q8(blocks, Vec(32)).at(0), 0);
    for (float x : {-100.0f, -3.5f, 0.0f, 0.1f, 1.0f, 5.0f, 100.0f})
        near(silu(x), x / (1.0f + std::exp(-x)));
    Vec pair{3, 4};
    rms_norm(pair, Vec{1, 2}, 0.0f);
    near(pair[0], 3/std::sqrt(12.5f));
    near(pair[1], 8/std::sqrt(12.5f));
    try {
        matvec_q8(blocks, Vec(63));
        return 1;
    } catch (const std::invalid_argument&) {}
    return 0;
}
