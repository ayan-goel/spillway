#include "delta.hpp"
#include <cmath>
#include <stdexcept>

using namespace spillway;

int main() {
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
