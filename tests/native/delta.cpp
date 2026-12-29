#include "delta.hpp"
#include <cmath>
#include <bit>
#include <cstring>
#include <stdexcept>

using namespace spillway;

int main() {
    Vec x(2048), weights(2048);
    std::vector<std::byte> storage(1 + weights.size()*sizeof(float));
    for (unsigned i = 0; i < x.size(); ++i) x[i] = std::sin(float(i));
    // Deliberately offset the byte view. Direct tensor reads must preserve
    // the existing SIMD reduction even without a naturally aligned pointer.
    for (unsigned row = 0; row < 256; ++row) {
        for (unsigned i = 0; i < x.size(); ++i) weights[i] = std::cos(float(i+row));
        std::memcpy(storage.data()+1, weights.data(), storage.size()-1);
        float mapped = dot_mapped(x, Bytes(storage).subspan(1));
        float copied = dot_f32(x.data(), weights.data(), x.size());
        if (std::bit_cast<unsigned>(mapped) != std::bit_cast<unsigned>(copied)) return 1;
    }
    try {
        dot_mapped(x, Bytes(storage).subspan(2));
        return 1;
    } catch (const std::invalid_argument&) {}

    Vec k(128), q(128), v(128), state(128*128), result(128);
    k[0] = q[0] = 1.0f;
    v[2] = 2;
    // With a unit key, the state starts at beta*V and decays before the
    // next innovation. The other output channels must stay exactly zero.
    delta_update(state, q, k, v, 1.0f, 0.5f, result);
    if (state[256] != 1 || std::abs(result[2]-1/std::sqrt(128.0f)) > 1e-6f) return 1;
    delta_update(state, q, k, v, 0.5f, 0.5f, result);
    if (state[256] != 1.25f || result[1] != 0) return 1;
    q[0] = 0; q[1] = 1;
    delta_update(state, q, k, v, 1.0f, 1.0f, result);
    if (state[256] != 2 || result[2] != 0) return 1;
}
