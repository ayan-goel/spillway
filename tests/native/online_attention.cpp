#include "online_attention.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

using namespace spillway;

int main() {
    static_assert(attention_chunk(256) == 256);
    static_assert(attention_chunk(257) == 64);
    static_assert(attention_chunk(512) == 64);
    static_assert(attention_chunk(513) == 96);
    static_assert(attention_chunk(2048) == 256);

    try {
        reduce_attention<1>(0, [](unsigned) { return 0.f; },
                            [](unsigned) { return std::array<float, 1>{}; });
        return 1;
    } catch (const std::invalid_argument&) {}

    // Compare online accumulation with a two-pass double-precision oracle.
    // The large offset overflows an implementation without max subtraction.
    for (unsigned count : {1u, 256u, 257u, 260u, 511u, 512u, 513u, 2048u}) {
        for (int direction : {1, -1}) {
            auto score = [&](unsigned t) { return 1024.f + direction*float(t%151)/8; };
            auto value = [](unsigned t) {
                return std::array<_Float16, 2>{_Float16(int(t%19)-9), _Float16(1)};
            };
            auto result = reduce_attention<2>(count, score, value);
            double mass = 0, total = 0;
            for (unsigned t = 0; t < count; ++t) {
                double w = std::exp(double(score(t))-1024);
                mass += w;
                total += w*value(t)[0];
            }
            // Allow FP32 summation error across up to 2,048 contributions.
            if (!(std::abs(result[0]-total/mass) < 1e-5 && std::abs(result[1]-1) < 1e-5))
                throw std::runtime_error("Unstable attention reduction");
        }
    }
}
