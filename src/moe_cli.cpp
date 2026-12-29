#include "qwen35.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iostream>

unsigned parse(std::string_view text) {
    unsigned n;
    auto end = text.data()+text.size();
    auto [after, err] = std::from_chars(text.data(), end, n);
    if (after != end || err != std::errc{}) throw std::invalid_argument("Expected unsigned integer");
    return n;
}

int main(int argc, char** argv) try {
    if (argc < 4) {
        std::cerr << "Usage: spillway-moe MODEL SLOTS TOKEN_ID...\n";
        return 2;
    }
    spillway::Qwen35 model(argv[1], parse(argv[2]));
    std::cout << '[';
    for (int i = 3; i < argc; ++i) {
        auto before = model.misses();
        auto start = std::chrono::steady_clock::now();
        auto result = model.step(parse(argv[i]));
        auto elapsed = std::chrono::steady_clock::now()-start;
        if (!std::all_of(result.begin(), result.end(), [](float v){return std::isfinite(v);}))
            throw std::runtime_error("Nonfinite logits");
        if (i > 3) std::cout << ',';
        std::cout << "{\"next\":" << std::max_element(result.begin(), result.end()) - result.begin()
                  << ",\"ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
                  << ",\"misses\":" << model.misses()-before << ",\"layers\":[";
        unsigned layer = 0;
        for (auto& ids : model.routes()) {
            if (layer++) std::cout << ',';
            std::cout << '[';
            for (unsigned j = 0; j < 8; ++j) std::cout << (j ? "," : "") << ids[j];
            std::cout << ']';
        }
        std::cout << "]}" << std::flush;
    }
    std::cout << "]\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
