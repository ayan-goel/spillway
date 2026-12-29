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

void emit(const std::array<spillway::Choices, 40>& layers) {
    unsigned layer = 0;
    for (auto& ids : layers) {
        if (layer++) std::cout << ',';
        std::cout << '[';
        for (unsigned j = 0; j < 8; ++j) std::cout << (j ? "," : "") << ids[j];
        std::cout << ']';
    }
}

int main(int argc, char** argv) try {
    if (argc < 4) {
        std::cerr << "Usage: spillway-moe MODEL SLOTS [--forecast|--prefetch] TOKEN_ID...\n";
        return 2;
    }
    const bool prefetch = std::string_view(argv[3]) == "--prefetch";
    spillway::Qwen35 model(argv[1], parse(argv[2]), prefetch);
    std::cout << '[';
    bool forecast = std::string_view(argv[3]) == "--forecast";
    int start_index = (forecast || prefetch) ? 4 : 3;
    if (argc == start_index) return 2;
    for (int i = start_index; i < argc; ++i) {
        auto before = model.misses(), issued = model.issued(), useful = model.useful();
        auto start = std::chrono::steady_clock::now();
        auto result = model.step(parse(argv[i]), forecast);
        auto elapsed = std::chrono::steady_clock::now()-start;
        if (!std::all_of(result.begin(), result.end(), [](float v){return std::isfinite(v);}))
            throw std::runtime_error("Nonfinite logits");
        if (i > start_index) std::cout << ',';
        std::cout << "{\"next\":" << std::max_element(result.begin(), result.end()) - result.begin()
                  << ",\"ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
                  << ",\"issued\":" << model.issued()-issued << ",\"useful\":" << model.useful()-useful
                  << ",\"misses\":" << model.misses()-before << ",\"layers\":[";
        emit(model.routes());
        if (forecast) {
            std::cout << "],\"forecast\":[";
            emit(model.forecasts());
        }
        std::cout << "]}" << std::flush;
    }
    std::cout << "]\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
