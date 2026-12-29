#pragma once
#include "qwen3.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>

namespace spillway {

// Match the b13791 synthetic generation pattern for the dense control. This
// measures model steps including logits, excluding sampling and initialization.
inline void time_decode(Qwen3& model) {
    std::srand(1);
    auto token = [] { return std::rand() % 151936; };
    model.step(token());
    token(); // The warmup also draws the next unused ID in llama-bench.
    model.reset();
    auto id = token();
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < 64; ++i) {
        model.step(id);
        id = token();
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start);
    std::cout << ns.count() << '\n';
}

} // namespace spillway
