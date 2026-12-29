// Compile this driver separately so the measured Spillway process never loads
// llama.cpp. Both builds share input parsing, timing and greedy selection.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

#include "engines.hpp"

int main(int argc, char** argv) try {
    if (argc != 67) return 2;
    Engine engine(argv[1], std::stoul(argv[2]));
    // Seed both implementations with the same untimed step and no retained context.
    engine.step(16807);
    engine.reset();
    std::cout << '[';
    for (int i = 3; i < argc; ++i) {
        unsigned token = std::stoul(argv[i]);
        auto start = std::chrono::steady_clock::now();
        auto logits = engine.step(token);
        auto next = std::max_element(logits.begin(), logits.end()) - logits.begin();
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (i > 3) std::cout << ',';
        std::cout << "{\"token\":" << token << ",\"next\":" << next
                  << ",\"ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
                  << '}';
    }
    std::cout << "]\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
