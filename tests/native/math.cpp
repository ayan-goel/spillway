#include "math.hpp"
#ifdef __APPLE__
#include "kmath.hpp"
#endif
#include <array>
#include <cmath>
#include <stdexcept>
using namespace spillway;

void near(float x, float y) {
    if (!(std::abs(x-y) < 1e-5f)) throw std::runtime_error("Unexpected math result");
}

void row_splits() {
    // Odd block counts exercise the scalar tail. Uneven row counts check
    // that the final worker owns the remainder without a second reduction.
    for (unsigned width : {32u, 96u, 2048u}) {
        Vec x(width);
        for (unsigned i = 0; i < width; ++i) x[i] = std::sin(0.17f*i);
        for (unsigned height : {1u, 5u, 17u, 257u}) {
            std::vector<Block> w(width/32*height);
            for (unsigned i = 0; i < w.size(); ++i) {
                w[i].scale = _Float16((i%19+1)*0.015625f);
                for (int j = 0; j < 32; ++j) w[i].values[j] = int((31*i+9*j)%255)-127;
            }
            auto bytes = std::as_bytes(std::span(w));
            const auto expected = matvec_q8(bytes, x);
            for (auto workers : {2u, 4u, 6u, 8u})
                if (matvec_q8_split(bytes, x, workers) != expected)
                    throw std::runtime_error("Row partition changed output");
        }
    }
}

#ifdef __APPLE__
void k_group_extremes() {
    // Maximal scale and packed values exercise the full integer sum.
    // Zeroing the minimum isolates both possible signs of the activation.
    for (unsigned type : {12u, 13u}) {
        const unsigned peak = type == 12 ? 15 : 31;
        std::vector<std::byte> block(type == 12 ? 144 : 176, std::byte{0xff});
        block[0] = block[2] = block[3] = std::byte{};
        block[1] = std::byte{0x3c};
        for (int value : {-127, 0, 127}) {
            auto y = matvec_k(type, block, Vec(256, value));
            if (y.size() != 1 || y[0] != float(value * int(peak) * 63 * 256))
                throw std::runtime_error("Incorrect K-block sum");
        }
    }
}
#endif

int main() {
#ifdef __APPLE__
    k_group_extremes();
#endif
    row_splits();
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
